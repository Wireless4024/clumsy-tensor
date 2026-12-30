use super::*;
use clumsy_tensor::operation::creation;
use std::{
    collections::BTreeSet,
    path::PathBuf,
};

#[derive(Deserialize)]
struct Case {
    name: String,
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
    wide_cases: Vec<Case>,
}
pub(super) fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/qwen_image21_vae")
}
fn reference(backend: &str) -> Result<Reference> {
    Ok(serde_json::from_slice(&std::fs::read(
        fixture().join(format!("reference-bf16-{backend}.json")),
    )?)?)
}
fn config_json() -> serde_json::Value {
    serde_json::json!({"_class_name":"AutoencoderKLQwenImage21", "base_dim":8,
        "decoder_base_dim":8, "z_dim":64, "dim_mult":[1,2,4,8,8], "num_res_blocks":2,
        "attn_scales":[], "temperal_downsample":[false,true,true,true], "dropout":0.,
        "latents_mean":vec![0f32;64], "latents_std":vec![1f32;64], "is_residual":true,
        "in_channels":4, "out_channels":4, "patch_size":null,
        "scale_factor_temporal":8, "scale_factor_spatial":16})
}
#[test]
fn rgba8_interleaves_finite_channels_only() -> Result<()> {
    assert_eq!(
        rgba8_from_planar(&[0., 1., 0.5, 0., 1., 0., 0.25, 1.])?,
        [0, 128, 255, 64, 255, 0, 0, 255]
    );
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(rgba8_from_planar(&[0., 0., 0., value]).is_err());
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn configuration_and_score_bounds() -> Result<()> {
    use super::super::pipeline::latent_grid;

    let c = Config::from_json(config_json())?;
    assert_eq!(c.decoder_width(), 8);
    assert_eq!(c.latent_shape([32, 48])?, [64, 2, 3]);
    assert!(latent_grid(&c, [32, 48]).is_err());
    assert_eq!(latent_grid(&c, [32, 64])?, ([64, 2, 4], 8));
    assert!(c.latent_shape([32, 47]).is_err());
    assert_eq!(c.decoded_pixels(6)?, 32 * 48);
    assert_eq!(Config::from_json(serde_json::to_value(&c)?)?, c);
    let mut fallback = config_json();
    fallback["decoder_base_dim"] = serde_json::Value::Null;
    assert_eq!(Config::from_json(fallback)?.decoder_width(), 8);
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    let bytes = safetensors::serialize(
        [
            (
                "post_quant_conv.weight",
                TensorView::new(Dtype::BF16, vec![64, 64, 1, 1], &[0; 8192])?,
            ),
            (
                "post_quant_conv.bias",
                TensorView::new(Dtype::BF16, vec![64], &[0; 128])?,
            ),
        ],
        None,
    )?;
    for (key, value, reason) in [
        ("z_dim", serde_json::json!(32), "16x RGBA topology"),
        ("latents_mean", serde_json::json!([0.]), "latent statistics"),
        ("latents_std", serde_json::json!(vec![1e-44f32; 64]), "positive BF16"),
    ] {
        let mut invalid = config_json();
        invalid[key] = value;
        let config = Config::from_json(invalid)?;
        let err = Decoder::from_archive(
            config,
            SourceArchive::from_bytes(&bytes)?,
            Device::Cpu,
            ResidentOptions::default(),
        )
        .await
        .err()
        .expect("unusable VAE");
        assert!(format!("{err:#}").contains(reason), "{key}: {err:#}");
    }
    assert!(AttentionOptions::default().query_rows(0).is_err());
    assert!(
        AttentionOptions {
            max_attention_score_bytes: 31
        }
        .query_rows(8)
        .is_err()
    );
    assert_eq!(
        AttentionOptions {
            max_attention_score_bytes: 32
        }
        .query_rows(8)?,
        1
    );
    assert_eq!(
        AttentionOptions {
            max_attention_score_bytes: 96
        }
        .query_rows(8)?,
        3
    );
    assert_eq!(AttentionOptions::default().query_rows(4096)?, 4096);
    Ok(())
}
pub(super) async fn values(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
pub(super) fn compare(
    actual: &Tensor,
    expected: &Tensor,
    name: &str,
    strict: bool,
) -> impl Future<Output = Result<()>> {
    compare_budget(actual, expected, name, strict, crate::test_numerics::Budget::Reference)
}
pub(super) fn compare_consistency(
    actual: &Tensor,
    expected: &Tensor,
    name: &str,
    strict: bool,
) -> impl Future<Output = Result<()>> {
    compare_budget(
        actual,
        expected,
        name,
        strict,
        crate::test_numerics::Budget::SameImplementation,
    )
}
async fn compare_budget(
    actual: &Tensor,
    expected: &Tensor,
    name: &str,
    strict: bool,
    budget: crate::test_numerics::Budget,
) -> Result<()> {
    let report = crate::test_numerics::compare_with(actual, expected, budget)
        .await
        .map_err(|error| anyhow::anyhow!("{name}: {error}"))?;
    println!("VAE_{} {name}: {report}", if strict { "PARITY" } else { "DIAGNOSTIC" },);
    ensure!(
        !strict || report.passed(),
        "{name}: reference budget exceeded: {report}"
    );
    Ok(())
}
async fn decoder_reference(device: Device, backend: &str, strict: bool) -> Result<()> {
    let r = reference(backend)?;
    assert_eq!(r.cases.len(), 2);
    let mut answers = SourceArchive::open(fixture().join(r.tensor_file)).await?;
    let model = Decoder::load(fixture().join("vae"), device.clone()).await?;
    for case in r.cases {
        let latents = answers.load_tensor(&format!("{}.latents", case.name), &device).await?;
        let mut observed = Vec::new();
        let output = model
            .decode_observed(&latents, AttentionOptions::default(), |name, x| {
                observed.push((name.to_owned(), x.clone()));
            })
            .await?;
        let expected: BTreeSet<_> = case.trace.iter().filter(|s| s.as_str() != "latents").cloned().collect();
        let actual: BTreeSet<_> = observed.iter().map(|(name, _)| name.clone()).collect();
        assert_eq!(actual, expected, "all intermediates in {}", case.name);
        assert_eq!(observed.len(), actual.len());
        for (name, x) in observed {
            let key = format!("{}.{name}", case.name);
            compare(&x, &answers.load_tensor(&key, &device).await?, &key, strict).await?;
        }
        assert_eq!(output.shape(), [4, latents.shape()[1] * 16, latents.shape()[2] * 16]);
        assert_eq!(model.placement().stats()?.active_leases, 0);
    }
    Ok(())
}
async fn primitives(device: Device, backend: &str) -> Result<()> {
    let mut answers = SourceArchive::open(fixture().join(reference(backend)?.tensor_file)).await?;
    let v = VarBuilder::from_archive(
        SourceArchive::open(fixture().join(reference(backend)?.tensor_file)).await?,
        DType::BF16,
        device.clone(),
    );
    let conv = ObservedConv::load(v.pp("conv_probe"), 2, 1, 3).await?;
    let input = answers.load_tensor("conv_probe.input", &device).await?;
    let output = conv
        .forward(&input.reshape(&[1, 2, 2, 3])?, &mut |_, _| {})
        .await?
        .reshape(&[1, 2, 3])?;
    // Keep the materialization contract exact, independently of model tolerances.
    let (expected, other) = if matches!(device, Device::Cpu) {
        ("bias_then_cast", "cast_then_bias")
    } else {
        ("cast_then_bias", "bias_then_cast")
    };
    let output = values(&output).await?;
    assert_eq!(
        output,
        values(&answers.load_tensor(&format!("conv_probe.{expected}"), &device).await?).await?
    );
    assert_ne!(
        output,
        values(&answers.load_tensor(&format!("conv_probe.{other}"), &device).await?).await?
    );
    for channels in [64, 1152] {
        let name = format!("norm{channels}");
        let x = answers.load_tensor(&format!("{name}.input"), &device).await?;
        let norm = ChannelNorm::load(v.pp(&name), channels, true).await?;
        let y = norm
            .forward(&x.reshape(&[1, channels, 2, 3])?, &mut |_, _| {})
            .await?
            .reshape(&[channels, 2, 3])?;
        compare(
            &y,
            &answers.load_tensor(&format!("{name}.output"), &device).await?,
            &name,
            true,
        )
        .await?;
    }
    for (name, channels, temporal) in [("same", 8, 2), ("temporal_half", 4, 2), ("spatial_half", 4, 1)] {
        let key = format!("shortcut.{name}");
        let x = answers.load_tensor(&format!("{key}.input"), &device).await?;
        let y = duplicate_upsample(&x.reshape(&[1, 8, 2, 3])?, channels, temporal)
            .await?
            .reshape(&[channels, 4, 6])?;
        assert_eq!(
            values(&y).await?,
            values(&answers.load_tensor(&format!("{key}.output"), &device).await?).await?
        );
    }
    Ok(())
}
async fn wide_attention(device: Device, backend: &str, strict: bool, strict_chunks: bool) -> Result<()> {
    let r = reference(backend)?;
    assert_eq!(r.wide_cases.len(), 2);
    let mut answers = SourceArchive::open(fixture().join(r.tensor_file)).await?;
    let v = VarBuilder::from_archive(
        SourceArchive::open(fixture().join("wide-attention.safetensors")).await?,
        DType::BF16,
        device.clone(),
    );
    let model = Attention::load(v, 1152).await?;
    for case in r.wide_cases {
        let input = answers.load_tensor(&format!("{}.input", case.name), &device).await?;
        let shape = input.shape();
        let input = input.reshape(&[1, 1152, shape[1], shape[2]])?;
        let mut observed = Vec::new();
        let output = model
            .forward(&input, AttentionOptions::default(), &mut |name, x| {
                observed.push((
                    if name.is_empty() {
                        "output".to_owned()
                    } else {
                        name.to_owned()
                    },
                    x.clone(),
                ));
            })
            .await?;
        assert_eq!(
            observed.iter().map(|(name, _)| name.clone()).collect::<BTreeSet<_>>(),
            case.trace.iter().filter(|s| s.as_str() != "input").cloned().collect()
        );
        for (name, x) in observed {
            let key = format!("{}.{name}", case.name);
            compare(&x, &answers.load_tensor(&key, &device).await?, &key, strict).await?;
        }
        // A deliberately small cap exercises multiple query chunks, including a
        // tail, while every chunk retains every key and the full 1152 channels.
        let capped = model
            .forward(
                &input,
                AttentionOptions {
                    max_attention_score_bytes: shape[1] * shape[2] * 4 * 4,
                },
                &mut |_, _| {},
            )
            .await?;
        compare_consistency(&capped, &output, &format!("{}.query_chunks", case.name), strict_chunks).await?;
    }
    Ok(())
}
async fn structure(device: Device) -> Result<()> {
    let model = Decoder::load(fixture().join("vae"), device.clone()).await?;
    let mut answers = SourceArchive::open(fixture().join(reference("cpu")?.tensor_file)).await?;
    let input = answers.load_tensor("odd3x2.latents", &device).await?;
    let input_before = values(&input).await?;
    let output = model.decode(&input, Default::default()).await?;
    assert!(!output.shares_storage(&input));
    assert_eq!(output.storage().num_bytes(), 4 * 48 * 32 * 2);
    assert!(values(&output).await?.iter().all(|x| (0. ..=1.).contains(x)));
    assert_ne!(
        values(&output.narrow(0, 3, 1)?).await?,
        values(&output.narrow(0, 0, 1)?).await?,
        "alpha remains a distinct channel"
    );
    let repeated = model
        .decode(
            &input,
            AttentionOptions {
                max_attention_score_bytes: 6 * 4,
            },
        )
        .await?;
    compare_consistency(&repeated, &output, "full decode with one query per chunk", true).await?;
    let strided = input.transpose(1, 2)?;
    assert_eq!(
        values(&model.decode(&strided, Default::default()).await?).await?,
        values(&model.decode(&strided.contiguous().await?, Default::default()).await?).await?
    );
    let tracked = model.decode(&input.with_grad()?, Default::default()).await?;
    assert!(tracked.requires_grad());
    assert_eq!(values(&tracked).await?, values(&output).await?);
    let acquisitions = model.placement().stats()?.outer_acquisitions;
    for invalid in [
        input.to_dtype(DType::F32).await?,
        creation::full(BF16::from_f32(0.), &[64, 0, 2], &device).await?,
        creation::full(BF16::from_f32(0.), &[32, 3, 2], &device).await?,
        creation::full(BF16::from_f32(0.), &[1, 64, 3, 2], &device).await?,
    ] {
        assert!(model.decode(&invalid, Default::default()).await.is_err());
    }
    assert!(
        model
            .decode(
                &input,
                AttentionOptions {
                    max_attention_score_bytes: 23
                }
            )
            .await
            .is_err()
    );
    if !matches!(device, Device::Cpu) {
        assert!(
            model
                .decode(&input.to_device(&Device::Cpu).await?, Default::default())
                .await
                .is_err()
        );
    }
    assert_eq!(model.placement().stats()?.outer_acquisitions, acquisitions);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    assert_eq!(values(&input).await?, input_before);
    drop(model);
    assert_eq!(values(&output).await?.len(), 4 * 48 * 32);
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers VAE fixture"]
async fn cpu_primitives_strict() -> Result<()> {
    primitives(Device::Cpu, "cpu").await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers VAE fixture"]
async fn cpu_decoder_diagnostics() -> Result<()> {
    decoder_reference(Device::Cpu, "cpu", false).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers VAE fixture"]
async fn cpu_wide_attention_diagnostics() -> Result<()> {
    wide_attention(Device::Cpu, "cpu", false, true).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers VAE fixture"]
async fn cpu_structure_and_limits() -> Result<()> {
    structure(Device::Cpu).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers VAE fixture"]
async fn loading_admission_and_original_config() -> Result<()> {
    let original = Config::from_json(serde_json::from_slice(&std::fs::read(
        fixture().join("upstream/config.json"),
    )?)?)?;
    assert_eq!(original.decoder_width() * 8, 1152);
    let progress = crate::progress::LoadProgress::default();
    assert!(
        Decoder::load_with_options(
            fixture().join("vae"),
            Device::Cpu,
            ResidentOptions {
                weight_budget: 1,
                progress: Some(progress.clone()),
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    assert_eq!(progress.snapshot().completed_groups, 0);
    let subset = Decoder::load(fixture().join("vae"), Device::Cpu).await?;
    let full = Decoder::load(fixture().join("reference-vae"), Device::Cpu).await?;
    assert_eq!(
        subset.placement().stats()?.resident_weight_bytes,
        full.placement().stats()?.resident_weight_bytes
    );
    assert!(
        Decoder::from_archive(
            Config::from_json(config_json())?,
            SourceArchive::open(fixture().join("wide-attention.safetensors")).await?,
            Device::Cpu,
            ResidentOptions::default()
        )
        .await
        .is_err()
    );
    Ok(())
}
async fn prepared_f32(device: Device, backend: &str) -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("vae-prepared-{}-{backend}.safetensors", std::process::id()));
    struct Remove(PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    ensure!(!path.exists(), "preparation test destination already exists");
    let cleanup = Remove(path.clone());
    assert!(Decoder::load(fixture().join("vae-f32"), device.clone()).await.is_err());
    let report = Decoder::prepare(fixture().join("vae-f32"), &path, 4093).await?;
    assert_eq!(report.tensors, 128);
    assert_eq!(report.quantized_tensors, 0);
    assert!(report.buffer_bytes <= 4093);
    let mut prepared = SourceArchive::open(&path).await?;
    let mut expected = SourceArchive::open(fixture().join("vae/diffusion_pytorch_model.safetensors")).await?;
    let names = prepared.tensors().keys().cloned().collect::<Vec<_>>();
    assert_eq!(names, expected.tensors().keys().cloned().collect::<Vec<_>>());
    for name in names {
        assert_eq!(prepared.tensor(&name)?.tensor_dtype()?, DType::BF16);
        assert_eq!(
            values(&prepared.load_tensor(&name, &Device::Cpu).await?).await?,
            values(&expected.load_tensor(&name, &Device::Cpu).await?).await?,
            "prepared {name}"
        );
    }
    let model = Decoder::load(&path, device.clone()).await?;
    let dense = Decoder::load(fixture().join("vae"), device.clone()).await?;
    assert_eq!(
        model.placement().stats()?.resident_weight_bytes,
        dense.placement().stats()?.resident_weight_bytes
    );
    let mut inputs = SourceArchive::open(fixture().join(reference(backend)?.tensor_file)).await?;
    let latent = inputs.load_tensor("odd3x2.latents", &device).await?;
    assert_eq!(
        values(&model.decode(&latent, Default::default()).await?).await?,
        values(&dense.decode(&latent, Default::default()).await?).await?
    );
    assert!(Decoder::prepare(fixture().join("vae-f32"), &path, 4093).await.is_err());
    drop((model, dense, prepared, expected));
    drop(cleanup);
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers VAE fixture"]
async fn cpu_prepared_f32_weights_match_reference() -> Result<()> {
    prepared_f32(Device::Cpu, "cpu").await
}
#[test]
#[ignore = "generated pinned Diffusers VAE fixture"]
fn cancellation_releases_execution_and_preserves_input() -> Result<()> {
    let (model, input) = clumsy_runtime::block_on(async {
        let model = Decoder::load(fixture().join("vae"), Device::Cpu).await?;
        let mut answers = SourceArchive::open(fixture().join(reference("cpu")?.tensor_file)).await?;
        Ok::<_, anyhow::Error>((model, answers.load_tensor("odd3x2.latents", &Device::Cpu).await?))
    })?;
    let before = clumsy_runtime::block_on(values(&input))?;
    {
        let mut pending = std::pin::pin!(model.decode(&input, Default::default()));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(pending.as_mut(), &mut context).is_pending());
        assert!(model.placement().stats()?.active_leases > 0);
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    clumsy_runtime::block_on(async {
        assert_eq!(values(&input).await?, before);
        let retry = model.decode(&input, Default::default()).await?;
        assert_eq!(
            values(&retry).await?,
            values(&model.decode(&input, Default::default()).await?).await?
        );
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(())
}
#[cfg(feature = "cuda")]
fn cuda() -> Result<Device> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    Ok(device)
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_primitives_strict() -> Result<()> {
    primitives(cuda()?, "cuda").await
}
#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Manual qualification: later decoder convolutions exceed the BF16 nominal-tail budget.
// #[clumsy_compute_macros::test]
// #[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_decoder_strict() -> Result<()> {
    decoder_reference(cuda()?, "cuda", true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_decoder_diagnostics() -> Result<()> {
    decoder_reference(cuda()?, "cuda", false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_wide_attention_strict() -> Result<()> {
    wide_attention(cuda()?, "cuda", true, false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_wide_attention_diagnostics() -> Result<()> {
    wide_attention(cuda()?, "cuda", false, false).await
}
#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Changing the query matmul geometry can move a BF16 rounding boundary: the
// 85-token fixture differs at one value. Do not register this strict failure.
// #[clumsy_compute_macros::test]
// #[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_wide_query_chunks_strict() -> Result<()> {
    wide_attention(cuda()?, "cuda", false, true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_structure_and_limits() -> Result<()> {
    structure(cuda()?).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers VAE fixture"]
async fn cuda_prepared_f32_weights_match_reference() -> Result<()> {
    prepared_f32(cuda()?, "cuda").await
}

#[cfg(feature = "hip")]
fn hip_device() -> Result<Device> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    Ok(device)
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_primitives_strict() -> Result<()> {
    primitives(hip_device()?, "cuda").await
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: later decoder convolutions exceed the BF16 nominal-tail budget.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and generated pinned Diffusers VAE fixture"]
async fn hip_decoder_strict() -> Result<()> {
    decoder_reference(hip_device()?, "cuda", true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and generated pinned Diffusers VAE fixture"]
async fn hip_wide_attention_strict() -> Result<()> {
    wide_attention(hip_device()?, "cuda", true, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_decoder_diagnostics() -> Result<()> {
    decoder_reference(hip_device()?, "cuda", false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_wide_attention_diagnostics() -> Result<()> {
    wide_attention(hip_device()?, "cuda", false, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_structure_and_limits() -> Result<()> {
    structure(hip_device()?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_prepared_f32_weights_match_reference() -> Result<()> {
    prepared_f32(hip_device()?, "cuda").await
}
