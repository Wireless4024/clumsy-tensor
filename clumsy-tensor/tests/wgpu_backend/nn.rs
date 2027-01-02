use super::*;
use clumsy_tensor::{
    operation::{
        linalg::solve_lower_unit,
        rotary_split_half,
    },
    spectral::{
        self,
        PadMode,
        RfftPlan,
        StftConfig,
    },
};
use coverage::Routes;

#[test]
#[ignore = "requires the all-generated transformer inventory and embedded bundle"]
fn transformer_inventory() -> Result<()> {
    use clumsy_kernels::transformer::{
        delta_conv,
        delta_gates,
        delta_norm,
        delta_qkv,
        gated_delta,
    };
    let routes = Routes::from([
        (delta_conv::clumsy_delta_conv4_bf16::TYPED.name(), "conv"),
        (delta_qkv::clumsy_delta_silu_qkv_bf16::TYPED.name(), "split_qkv"),
        (delta_gates::clumsy_delta_gates_bf16::TYPED.name(), "gates"),
        (delta_gates::clumsy_delta_gates_bf16_bias_bf16::TYPED.name(), "gates"),
        (delta_norm::clumsy_delta_norm128_bf16_f32::TYPED.name(), "normalize"),
        (
            delta_norm::clumsy_delta_norm128_bf16_f32_backward::TYPED.name(),
            "blocked: tracked normalize needs the eager column-sum tree, not indexed sums",
        ),
        (delta_norm::clumsy_delta_gated_norm128_bf16::TYPED.name(), "gated_norm"),
        (gated_delta::clumsy_gated_delta_step128_f32::TYPED.name(), "step"),
    ]);
    let slots = [
        delta_conv::clumsy_delta_conv4_slots_bf16::TYPED.name(),
        gated_delta::clumsy_gated_delta_slots128_f32::TYPED.name(),
    ];
    coverage::verify(&clumsy_kernels::TRANSFORMER, routes, &slots, Routes::new())
}

#[test]
#[ignore = "requires the all-generated NN inventory and embedded bundle"]
fn inventory() -> Result<()> {
    use clumsy_kernels::nn::{
        cache,
        gemm,
        rotary,
        spectral,
        stream,
        triangular,
    };
    let routes = Routes::from([
        (spectral::clumsy_rfft_stft_f32::TYPED.name(), "RFFT and STFT"),
        (
            spectral::clumsy_complex_power_f32::TYPED.name(),
            "complex magnitude and power",
        ),
        (
            triangular::clumsy_solve_lower_unit_f32::TYPED.name(),
            "unit lower solve and VJP",
        ),
        (rotary::clumsy_rotary64_head256_bf16::TYPED.name(), "cached rotary"),
        (
            rotary::clumsy_rotary64_head256_bf16_backward_f32::TYPED.name(),
            "cached rotary input VJP",
        ),
        (
            stream::clumsy_attention_stream_bf16::TYPED.name(),
            "dense and paged BF16 streaming attention",
        ),
        (
            stream::clumsy_attention_stream_training_bf16::TYPED.name(),
            "tracked BF16 streaming attention and LSE",
        ),
        (
            stream::clumsy_attention_stream_backward_bf16::TYPED.name(),
            "dense and paged BF16 streaming gradients",
        ),
        (
            stream::clumsy_attention_backward_finalize::TYPED.name(),
            "round and reduce streaming KV gradients",
        ),
        (cache::clumsy_cache_qk::TYPED.name(), "F32PagedKv attention scores"),
        (cache::clumsy_cache_av::TYPED.name(), "F32PagedKv attention values"),
        (cache::clumsy_slab_narrow::TYPED.name(), "F32 to BF16 KV append"),
        (cache::clumsy_slab_bf16::TYPED.name(), "BF16 KV append"),
        (cache::clumsy_slab_f32::TYPED.name(), "F32 KV append"),
        // The NN shader build enables ggml independently of the Tensor host.
        ("clumsy_slab_q8", "BF16 to Q8_0 KV append with ggml"),
        ("clumsy_attention_stream_q8", "paged Q8_0 inference with ggml"),
        (
            gemm::clumsy_gemm_bf16_f32_16x16::TYPED.name(),
            "kernel only: BF16 product with F32 output",
        ),
        (gemm::clumsy_gemm_f32_32x32::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemm_f32_64x64::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemm_shader_bf16::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemm_shader_bf16_coop::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemv_shader_bf16::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemm_shader_f16::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemm_shader_e4m3fn::TYPED.name(), "matmul and GEMM"),
        (gemm::clumsy_gemm_shader_e5m2::TYPED.name(), "matmul and GEMM"),
    ]);
    coverage::verify(&clumsy_kernels::NN, routes, &[], Routes::new())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with shader Float64"]
async fn spectral_views() -> Result<()> {
    let owner = vulkan(&["nn"])?;
    // Odd radix-five frames, gapped batches, strided window and an incomplete tail.
    let data = (0..127).map(|i| ((i * 13 % 31) as f32 - 15.) / 32.).collect::<Vec<_>>();
    let run = async |device: &Device| -> Result<[Tensor; 4]> {
        let plan = RfftPlan::new(25, device).await?;
        let base = Tensor::from_slice_on(&data, &[data.len()], device).await?;
        let signal = base.view(DynLayout::strided(&[2, 29], &[61, 2])?, 3)?;
        let window = base.view(DynLayout::strided(&[25], &[3])?, 1)?;
        let config = StftConfig {
            hop_length: 7,
            center: true,
            pad_mode: PadMode::Constant,
        };
        let fft = plan.rfft(&signal.narrow(1, 2, 25)?).await?;
        let stft = plan.stft(&signal, &window, config).await?;
        let pairs = stft.narrow(2, 1, 3)?;
        Ok([
            fft,
            stft,
            spectral::magnitude(&pairs).await?,
            spectral::power(&pairs).await?,
        ])
    };
    let reference = run(&Device::Cpu).await?;
    for (i, (actual, expected)) in run(&owner).await?.iter().zip(reference).enumerate() {
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(actual.shape(), expected.shape());
        for (a, &b) in f32_values(actual)
            .await?
            .into_iter()
            .zip(expected.as_slice::<f32>()?.iter())
        {
            let (a, b) = (f64::from(a), f64::from(b));
            assert!((a - b).abs() <= 3e-5 + 3e-5 * b.abs(), "output {i}: {a} vs {b}");
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with features=none"]
async fn no_float64() -> Result<()> {
    let owner = vulkan(&["nn"])?;
    let plan = RfftPlan::new(2, &owner).await?;
    let x = Tensor::from_slice_on(&[2f32, -1.], &[2], &owner).await?;
    let spectrum = plan.rfft(&x).await?;
    assert_eq!(f32_values(&spectrum).await?, [1., 0., 3., 0.]);
    for result in [spectral::magnitude(&spectrum).await, spectral::power(&spectrum).await] {
        let error = result.unwrap_err();
        assert!(error.is::<UnsupportedOperation>(), "{error:#}");
    }
    assert_eq!(spectral::power(&spectrum.narrow(0, 0, 0)?).await?.numel(), 0);
    Ok(())
}

async fn rotary(owner: &Device) -> Result<()> {
    let values = (0..769)
        .map(|i| BF16::from_f32((i % 29) as f32 / 8. - 1.))
        .collect::<Vec<_>>();
    let run = async |device: &Device| -> Result<(Tensor, Tensor)> {
        let base = Tensor::from_slice_on(&values, &[values.len()], device).await?;
        let x = base.narrow(0, 1, 768)?.reshape(&[1, 3, 256])?.with_grad()?;
        let c = base.narrow(0, 3, 32)?.reshape(&[1, 1, 32])?;
        let s = base.narrow(0, 37, 32)?.reshape(&[1, 1, 32])?;
        let y = rotary_split_half(&x, &c, &s, true).await?;
        Ok((x, y))
    };
    let (cpu, expected) = run(&Device::Cpu).await?;
    let (gpu, actual) = run(owner).await?;
    coverage::exact(&expected, &actual, owner).await?;
    for (a, b) in coverage::stepped_seeds(&expected, owner).await? {
        let reference = backward(&expected, Some(&a), BackwardMode::Detached).await?;
        let gradients = backward(&actual, Some(&b), BackwardMode::Detached).await?;
        coverage::exact(reference.get(&cpu)?.unwrap(), gradients.get(&gpu)?.unwrap(), owner).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V"]
async fn cached_rotary() -> Result<()> {
    rotary(&vulkan(&["nn", "data"])?).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires the solve and forward-only rotary NN diagnostic bundle"]
async fn filtered_adjoint() -> Result<()> {
    let owner = vulkan(&["nn", "indexing", "data", "unary", "binary"])?;
    let a = Tensor::from_slice_on(&[0f32, 0., 3., 0.], &[2, 2], &owner).await?;
    let b = Tensor::from_slice_on(&[2f32, 5.], &[2, 1], &owner).await?.with_grad()?;
    // An RHS gradient needs the solve again but not a matrix product.
    let y = solve_lower_unit(&a, &b).await?;
    assert_eq!(f32_values(&y).await?, [2., -1.]);
    let grad = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(f32_values(grad.get(&b)?.unwrap()).await?, [-2., 1.]);
    let error = solve_lower_unit(&a.with_grad()?, &b).await.unwrap_err();
    assert!(error.is::<UnsupportedOperation>(), "{error:#}");
    // Without its adjoint, cached rotary must use ordinary differentiable operations.
    rotary(&owner).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V with NN, data and reduce shaders"]
async fn paged_views() -> Result<()> {
    use clumsy_tensor::paged::{
        KvSequence,
        PagedKv,
    };

    async fn run<const BF: bool>(device: &Device, dtype: DType) -> Result<(Tensor, Tensor)> {
        const D: usize = 33;
        const ROW: usize = 8 * D;
        let mut cache = PagedKv::<BF>::new(2, 4, 3, 2, D, device).await?;
        let batch = cache
            .prepare_capacity(
                &[
                    KvSequence {
                        position: 0,
                        count: 5,
                        blocks: &[2, 0],
                    },
                    KvSequence {
                        position: 0,
                        count: 2,
                        blocks: &[3],
                    },
                ],
                9,
            )
            .await?;
        // One offset projection: Q and K interleave heads, V has contiguous channels.
        let n = batch.token_count();
        let data = (0..1 + n * ROW)
            .map(|i| ((i * 13 % 47) as f32 - 23.) / 31.)
            .collect::<Vec<_>>();
        let base = Tensor::from_slice_on(&data, &[data.len()], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let q = base.view(DynLayout::strided(&[n, 4, D], &[ROW, 1, 4])?, 1)?;
        let k = base.view(DynLayout::strided(&[n, 2, D], &[ROW, 1, 2])?, 1 + 4 * D)?;
        let v = base.view(DynLayout::strided(&[n, 2, D], &[ROW, D, 1])?, 1 + 6 * D)?;
        let output = cache.append_attention(1, &batch, &q, &k, &v, 0.125).await?;
        Ok((cache.storage(), output))
    }

    async fn check<const BF: bool>(owner: &Device, dtype: DType) -> Result<()> {
        let (cache, expected) = run::<BF>(&Device::Cpu, dtype).await?;
        let (actual_cache, actual) = run::<BF>(owner, dtype).await?;
        // Check both planes, the unwritten slots and the untouched layer.
        coverage::exact(&cache, &actual_cache, owner).await?;
        if BF {
            return coverage::exact(&expected, &actual, owner).await;
        }
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(actual.shape(), expected.shape());
        let values = f32_values(&actual).await?;
        for (i, (&a, &b)) in values.iter().zip(expected.as_slice::<f32>()?.iter()).enumerate() {
            assert!((a - b).abs() <= 1e-6, "F32 paged attention [{i}]: {a} vs {b}");
        }
        Ok(())
    }

    let owner = vulkan(&["nn", "reduce", "data"])?;
    check::<false>(&owner, DType::F32).await?;
    check::<true>(&owner, DType::BF16).await?;
    check::<true>(&owner, DType::F32).await
}
