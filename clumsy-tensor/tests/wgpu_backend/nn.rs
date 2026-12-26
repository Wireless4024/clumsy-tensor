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
        paged,
        rotary,
        spectral,
        triangular,
    };
    let mut routes = Routes::<Box<str>>::new();
    for (name, route) in [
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
            paged::portable::clumsy_attention_stream_bf16::TYPED.name(),
            "dense and paged BF16 streaming attention",
        ),
        (
            paged::portable::clumsy_attention_stream_training_bf16::TYPED.name(),
            "tracked BF16 streaming attention and LSE",
        ),
        (
            paged::portable::clumsy_attention_stream_backward_bf16::TYPED.name(),
            "dense and paged BF16 streaming gradients",
        ),
        (paged::clumsy_paged_qk_f32::TYPED.name(), "F32PagedKv attention scores"),
        (paged::clumsy_paged_av_f32::TYPED.name(), "F32PagedKv attention values"),
        (paged::clumsy_kv_append_bf16::TYPED.name(), "F32 to BF16 KV append"),
        (paged::clumsy_kv_append_f32::TYPED.name(), "F32 KV append"),
        (paged::clumsy_kv_append_native_bf16::TYPED.name(), "BF16 KV append"),
        (
            "clumsy_attention_backward_prepare",
            "blocked: tiled backward only; streaming computes its own delta",
        ),
        (
            paged::flash::finalize::clumsy_attention_backward_finalize::TYPED.name(),
            "round and reduce streaming KV gradients",
        ),
        (
            "clumsy_turboquant_query",
            "blocked: TurboQuant attention lacks the tiled consumer",
        ),
        (
            "clumsy_turboquant_output",
            "blocked: TurboQuant attention lacks the tiled producer",
        ),
    ] {
        routes.insert(name.into(), route);
    }
    for kind in ["", "bf16_", "basis_"] {
        for width in [32, 64, 256, 512] {
            for splits in [2, 4, 8, 16, 32, 64, 128] {
                routes.insert(
                    format!("clumsy_flash_combine_{kind}d{width}_s{splits}").into(),
                    "blocked: no flash split producer",
                );
            }
        }
    }
    products(&mut routes);
    coverage::verify(&clumsy_kernels::NN, routes, &[], exclusions())
}

// Count the closed set of product alternatives, not every future export
// whose name happens to start with matmul. Dense GEMM belongs to #101.
fn products(routes: &mut Routes<Box<str>>) {
    routes.insert(
        "clumsy_matmul_bias_bf16".into(),
        "blocked: the BF16 bias epilogue lacks shader launch admission (#101)",
    );
    let dense = "matmul and GEMM alternatives (#101)";
    for name in [
        "gemm_alu_direct_a_bt_f32",
        "gemm_alu_direct_a_overlap2_f32",
        "gemm_alu_direct_a_s1_f32",
        "gemm_alu_shared64_fma_f32",
        "gemm_alu_splitk_64x128_f32",
        "gemm_alu_splitk_reduce_f32",
        "gemm_simt_frag4_64_f32",
        "gemv_bf16_f32_inline",
        "gemv_rows_bf16_f32_bt",
        "matmul_f32",
        "matmul_f32_f32",
        "matmul_f32_f32_inline",
        "matmul_f64",
        "matmul_f64_f64",
        "matmul_bf16_f32_coop_inline",
    ] {
        routes.insert(format!("clumsy_{name}").into(), dense);
    }
    for pair in [
        "bf16_f32",
        "f16_f16",
        "f16_f32",
        "f8e4m3fn_f16",
        "f8e4m3fn_f32",
        "f8e5m2_f16",
        "f8e5m2_f32",
        "tf32_f32",
    ] {
        let suffixes: &[&str] = match pair {
            "tf32_f32" => &[],
            "f16_f32" => &["", "_bt_small", "_inline"],
            "bf16_f32" | "f8e4m3fn_f32" | "f8e5m2_f32" => &["", "_bt", "_bt_small", "_inline"],
            _ => &["", "_bt", "_bt_small"],
        };
        for suffix in suffixes {
            routes.insert(format!("clumsy_matmul_{pair}{suffix}").into(), dense);
        }
        for tile in ["compact", "deep", "large", "wide", "wide_s1", "wide_u32"] {
            if (tile == "wide_s1" && !matches!(pair, "bf16_f32" | "f16_f32"))
                || (tile == "wide_u32" && pair != "bf16_f32")
            {
                continue;
            }
            for tail in ["", "_m_tail"] {
                routes.insert(format!("clumsy_matmul_mma_{pair}_{tile}{tail}").into(), dense);
            }
        }
    }
    for lhs in ["f32", "bf16", "f16"] {
        for weights in ["scaled_f8e4m3fn", "scaled_f8e5m2", "block_scaled_f8e4m3fn"] {
            for decoded in ["f32", "bf16", "f16"] {
                for mode in ["mmq", "mmvq"] {
                    routes.insert(
                        format!("clumsy_matmul_{lhs}_{weights}_{decoded}_{mode}").into(),
                        "encoded matmul alternatives: WGPU decodes before the product",
                    );
                }
            }
        }
    }
}

fn exclusions() -> Routes<Box<str>> {
    let mut entries = Routes::<Box<str>>::new();
    let mut exclude = |name: &str, reason| {
        entries.insert(format!("clumsy_{name}").into(), reason);
    };
    let bf16 = "tiled attention requires the BF16 matrix engine and launch-owned scratch";
    for tile in [
        "32_n128",
        "32_n256",
        "64_n64",
        "64_n128",
        "64_n256",
        "128_n64",
        "128_n128",
        "256_n32",
        "256_n64",
        "512_n16",
        "32_m128_n128",
        "64_m128_n128",
        "128_m128_n32",
        "128_m128_n64",
    ] {
        exclude(&format!("bf16_d{tile}"), bf16);
        exclude(&format!("bf16_d{tile}_native"), bf16);
        if !tile.contains("_m") {
            exclude(&format!("bf16_d{tile}_turboquant"), bf16);
        }
    }
    for width in [32, 64, 128, 256, 512] {
        exclude(&format!("masked_d{width}"), bf16);
        for suffix in ["", "_single"] {
            exclude(
                &format!("fp8_d{width}{suffix}"),
                "tiled attention requires the FP8 matrix engine and launch-owned scratch",
            );
            exclude(
                &format!("fp8_backward_d{width}{suffix}"),
                "FP8 attention backward requires matrix fragments and device F32 atomic add",
            );
        }
    }
    for lhs in ["bf16", "f16", "f32"] {
        for rhs in ["e4m3fn", "e5m2"] {
            exclude(
                &format!("matmul_scaled_fp8_{lhs}_{rhs}"),
                "scaled FP8 GEMM requires the FP8 matrix engine",
            );
        }
    }
    for kind in ["masked", "paged"] {
        exclude(
            &format!("{kind}_backward_bf16"),
            "attention backward requires device F32 atomic add",
        );
    }
    for kind in ["query", "output"] {
        exclude(
            &format!("turboquant_{kind}_tiled"),
            "tiled rotation requires the native TF32 matrix engine",
        );
    }
    exclude(
        "attention_backward_convert",
        "dQ conversion requires the producing BF16 matrix engine's fragment layout",
    );
    exclude("fp8_kv_append", "FP8 page append requires a trap on nonfinite input");
    exclude(
        "gemm_alu_splitk_fused_vec4_unroll8_f32",
        "fused split-K requires device-scope release/acquire completion flags",
    );
    exclude(
        "matmul_bf16_mxfp8_bf16_matrix",
        "MXFP8 requires the BF16 matrix engine and launch-owned scratch",
    );
    exclude(
        "turboquant_append",
        "TurboQuant append dynamically indexes arrays of storage bindings",
    );
    entries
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
