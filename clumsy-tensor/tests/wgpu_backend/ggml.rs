//! Reconstruct and multiply on the owner, distinguishing packed activation recipes.
use super::*;
use clumsy_compute::encoding::{
    BlockError,
    Q8_0,
};
use clumsy_tensor::{
    QuantizedFormat,
    quantized,
};
use coverage::Routes;

const BLOCKS: [&str; 13] = [
    "q8_0", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs", "q2_k", "q4_k", "q5_k",
    "q6_k",
];

pub(super) fn formats() -> impl Iterator<Item = QuantizedFormat> {
    BLOCKS
        .map(|stem| QuantizedFormat::from_block_name(stem).unwrap())
        .into_iter()
}

#[test]
#[ignore = "requires the all-generated GGML inventory and embedded bundle"]
fn inventory() -> Result<()> {
    let mut routes = Routes::<Box<str>>::new();
    let mut excluded = Routes::<Box<str>>::new();
    for dtype in ["f32", "f16", "bf16"] {
        for stem in BLOCKS {
            routes.insert(format!("clumsy_dequantize_{stem}_{dtype}").into(), "dequantize");
        }
        routes.insert(format!("clumsy_quantize_q8_0_{dtype}").into(), "quantize");
        for (stem, why) in [
            ("iq4_xs", "IQ4 fit requires private byte arrays"),
            ("q4_k", "affine K fit requires private byte arrays"),
            ("q5_k", "affine K fit requires private byte arrays"),
            ("q6_k", "Q6 fit requires private byte arrays"),
        ] {
            excluded.insert(format!("clumsy_quantize_{stem}_{dtype}").into(), why);
        }
    }

    // PackedProduct quantizes the activation too. It is not a substitute for
    // dense_product, which multiplies the original activation by decoded weights.
    let packed = "blocked: no Q8_1 activation pack contract for WGPU matmul";
    let mut stage = |name: &str| {
        routes.insert(format!("clumsy_ggml_{name}").into(), packed);
    };
    for pack in ["vector", "vector_rows", "d4", "ds4", "d2s6"] {
        stage(&format!("pack_{pack}"));
    }
    for stem in BLOCKS {
        let rows = if matches!(stem, "iq1_s" | "iq1_m" | "q2_k") {
            2
        } else {
            1
        };
        stage(&format!("mmvq_{stem}_1x{rows}"));
        stage(&format!("mmvq_{stem}_1x4"));
        for m in 2..=8 {
            stage(&format!("mmvq_{stem}_{m}x2"));
        }
        for tile in ["64x16", "64", "128"] {
            if tile == "128" && !matches!(stem, "q8_0" | "q4_k" | "q5_k" | "iq4_xs") {
                continue;
            }
            stage(&format!("mmq{tile}_{stem}"));
            stage(&format!("mmq{tile}_split_{stem}"));
            for k in [128, 256, 512] {
                stage(&format!("stream{k}_{tile}_{stem}"));
            }
        }
    }
    for stem in [
        "q5_k", "q6_k", "iq2_s", "iq2_xs", "iq2_xxs", "iq3_s", "iq3_xxs", "iq4_xs",
    ] {
        stage(&format!("mmq64_m64_{stem}"));
    }
    stage("mmq_sum_parts");
    for tile in ["64x16", "64", "128"] {
        for k in [128, 256] {
            stage(&format!("stream{k}_{tile}_finish"));
        }
    }
    coverage::verify(&clumsy_kernels::GGML, routes, &[], excluded)
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan with GGML and data shaders"]
async fn q8_0_encode() -> Result<()> {
    let owner = vulkan(&["ggml", "data"])?;
    let format = QuantizedFormat::Q8_0;
    // One more block than a workgroup, and a half-word tail in the byte payload.
    let values: Vec<_> = (0..65 * 64 + 1).map(|i| ((i * 13 % 255) as f32 - 127.) / 16.).collect();
    let host = Tensor::from_slice(&values, &[values.len()])?;
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let cpu = host.to_dtype(dtype).await?;
        let gpu = cpu.to_device(&owner).await?;
        for stride in [1, 2] {
            let layout = DynLayout::strided(&[65, 32], &[32 * stride, stride])?;
            let expected = quantized::quantize::<Q8_0>(&cpu.view(layout.clone(), 1)?).await?;
            let actual = quantized::quantize_direct(&gpu.view(layout, 1)?, format).await?;
            assert!(actual.device().same_device(&owner.as_ref()));
            assert_eq!(actual.quantization(), Some(format));
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(actual.shape(), [65, 32]);
            assert_eq!(
                quantized::encoded_bytes(&actual).await?,
                quantized::encoded_bytes(&expected).await?,
                "{dtype:?} stride {stride}"
            );
        }
    }
    let mut invalid = [1f32; 96];
    invalid[33] = f32::INFINITY;
    let source = Tensor::from_slice_on(&invalid, &[3, 32], &owner).await?;
    let error = quantized::quantize::<Q8_0>(&source).await.unwrap_err();
    assert!(
        matches!(error.downcast_ref::<BlockError>(), Some(BlockError::NonFinite)),
        "{error:#}"
    );
    assert!(quantized::quantize::<Q8_0>(&source.narrow(1, 0, 31)?).await.is_err());
    let empty = source.narrow(0, 0, 0)?;
    assert!(
        quantized::encoded_bytes(&quantized::quantize::<Q8_0>(&empty).await?)
            .await?
            .is_empty()
    );

    let weight = host.narrow(0, 1, 256)?.reshape(&[1, 256])?.to_device(&owner).await?;
    let error = quantized::quantize_direct(&weight, QuantizedFormat::Q4_K)
        .await
        .unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::UnsupportedBackend { .. })
        ),
        "{error:#}"
    );
    let tracked = weight.with_grad()?;
    assert!(quantized::quantize::<Q8_0>(&tracked).await.is_err());
    let packed = quantized::quantize_weight_training(&tracked, format).await?;
    let seed = host.narrow(0, 7, 256)?.reshape(&[1, 256])?;
    let gradients = backward(&packed, Some(&seed.to_device(&owner).await?), BackwardMode::Detached).await?;
    coverage::exact(&seed, gradients.get(&tracked)?.unwrap(), &owner).await
}
